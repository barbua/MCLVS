#!/usr/bin/env python
"""Train a window detector (MC-YOLOv8s, MC-DINOv3, the dense and hybrid models and the 1-scale ablations).

    python scripts/train.py --model mc --trunk yolov8s --split splits/mtsd_sp0 --out runs/mc_yolov8s_sp0

The checkpoint with the best held-out mAP@0.5 is recorded in <out>/run.json; <out>/history.json has the curves.
"""

import argparse
import os
import time

import numpy as np
import torch

from mclvs.data import MTSD_IMAGES, MTSD_TARGETS, Loader, SignDataset, TrainingImages
from mclvs.detector import KINDS, WindowDetector
from mclvs.losses import dense_loss, mc_loss
from mclvs.metrics import detection_map
from mclvs.runs import save_checkpoint, update_run, write_json
from mclvs.trunks import TRUNKS

SELECTION_N = {"mc": 16, "mc_1scale": 16, "hybrid": 128}  # samples per image on the held-out set; else all windows


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=KINDS, required=True)
    ap.add_argument("--trunk", choices=TRUNKS, default="yolov8s", help="yolov8s is fine-tuned, the others are frozen")
    ap.add_argument("--trunk_weights", help="COCO checkpoint of YOLOv8s (default weights/yolo/yolov8s.pt)")
    ap.add_argument("--split", required=True, help="directory with train.csv, heldout.csv and test.csv")
    ap.add_argument("--out", required=True, help="run directory")
    ap.add_argument("--data", default="data/mtsd", help="image folder with train/ and val/")
    ap.add_argument("--images", default=MTSD_IMAGES, help="image list")
    ap.add_argument("--targets", default=MTSD_TARGETS, help="sign boxes")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4, help="divided by 10 after 75%% of the epochs")
    ap.add_argument("--samples", type=int, default=16, help="Monte Carlo windows per training image")
    ap.add_argument("--patch", type=int, default=192, help="side of the zoomed patches (px)")
    ap.add_argument("--zoom_max", type=float, default=1.6, help="largest zoom of the augmentation")
    ap.add_argument("--eval_every", type=int, default=10, help="epochs between checkpoints")
    ap.add_argument("--select_T", type=float, default=0.5, help="sampling temperature of the checkpoint selection")
    ap.add_argument("--max_steps", type=int, help="stop every epoch after this many steps (for tests)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dataset = SignDataset(args.split, args.data, args.images, args.targets)
    train, heldout = TrainingImages(dataset, args.seed, args.zoom_max), dataset.load("heldout")

    model = WindowDetector(len(dataset.classes), args.model, args.trunk, args.trunk_weights, args.patch).cuda()
    if args.trunk == "yolov8s":
        model.feature.set_finetune(True)
    params = [p for p in model.parameters() if p.requires_grad]
    n_total, n_trained = (sum(p.numel() for p in ps) for ps in (model.parameters(), params))
    print(f"{len(train)} training and {len(heldout)} held-out images; {n_total} parameters, {n_trained} trained")
    optimizer = torch.optim.Adam(params, lr=args.lr)
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, [int(0.75 * args.epochs)], 0.1)
    loader = Loader(train, args.batch_size, args.workers, seed=args.seed)

    os.makedirs(args.out, exist_ok=True)
    training = {k: v for k, v in vars(args).items() if k not in ("model", "split", "out", "max_steps")}
    update_run(args.out, model=args.model, split=args.split, training=training)
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        train.epoch = epoch - 1
        start, total, steps = time.time(), {}, 0
        for images, indices in loader:
            x = images.cuda(non_blocking=True).float() / 255.0
            targets = train.batch_targets(indices, x.device)
            if args.model.startswith("mc"):
                loss, stats = mc_loss(model, x, targets, args.samples)
            else:
                loss, stats = dense_loss(model, x, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
            for k, v in stats.items():
                total[k] = total.get(k, 0.0) + v.item()
            steps += 1
            if steps == args.max_steps:
                break
        schedule.step()
        record = {"epoch": epoch, **{k: v / steps for k, v in total.items()}, "seconds": time.time() - start}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            N = SELECTION_N.get(args.model)
            score = detection_map(model, heldout, N=N, T=args.select_T, batch=4 if N == 16 else 2)
            model.train()
            record["heldout_mAP50"] = score
            name = f"weights_e{epoch:03d}.pt"
            save_checkpoint(model, os.path.join(args.out, name))
            if best is None or score > best:
                best = score
                update_run(args.out, checkpoint=name, epoch=epoch, heldout_mAP50=score)
        history.append(record)
        write_json(os.path.join(args.out, "history.json"), history)
        print("  ".join(f"{k} {v:.4g}" for k, v in record.items()), flush=True)


if __name__ == "__main__":
    main()
