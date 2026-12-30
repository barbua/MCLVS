#!/usr/bin/env python
"""Train Faster R-CNN R101-FPN with the images, augmentation and checkpoint selection of train.py.

python scripts/train_faster_rcnn.py --split splits/mtsd_sp0 --out runs/faster_rcnn_sp0
"""

import argparse
import math
import os
import time

import numpy as np
import torch

from mclvs.data import Loader, SignDataset, TrainingImages
from mclvs.faster_rcnn import FasterRCNNDetector
from mclvs.metrics import detection_map
from mclvs.runs import update_run, write_json

WARMUP = 500  # steps


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/mtsd")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01, help="divided by 10 after 75%% of the epochs")
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--max_steps", type=int, help="stop every epoch after this many steps (for tests)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dataset = SignDataset(args.split, args.data)
    train, heldout = TrainingImages(dataset, args.seed), dataset.load("heldout")
    model = FasterRCNNDetector(len(dataset.classes)).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    drop = int(0.75 * args.epochs) * math.ceil(len(train) / args.batch_size)

    def factor(step):
        warmup = min(1.0, 0.001 + 0.999 * (step + 1) / WARMUP)
        return warmup * (0.1 if step >= drop else 1.0)

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    loader = Loader(train, args.batch_size, args.workers, seed=args.seed)
    os.makedirs(args.out, exist_ok=True)
    training = {k: v for k, v in vars(args).items() if k not in ("split", "out", "max_steps")}
    update_run(args.out, model="faster_rcnn", split=args.split, training=training)
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        train.epoch = epoch - 1
        model.train()
        start, total, steps = time.time(), {}, 0
        for images, indices in loader:
            x = images.cuda(non_blocking=True).float() / 255.0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = model(x, train.batch_targets(indices, x.device))
            optimizer.zero_grad(set_to_none=True)
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            for k, v in losses.items():
                total[k] = total.get(k, 0.0) + v.item()
            steps += 1
            if steps == args.max_steps:
                break
        record = {"epoch": epoch, **{k: v / steps for k, v in total.items()}, "seconds": time.time() - start}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            score = record["heldout_mAP50"] = detection_map(model, heldout)
            name = f"weights_e{epoch:03d}.pt"
            torch.save(model.state_dict(), os.path.join(args.out, name))
            if best is None or score > best:
                best = score
                update_run(args.out, checkpoint=name, epoch=epoch, heldout_mAP50=score)
        history.append(record)
        write_json(os.path.join(args.out, "history.json"), history)
        print("  ".join(f"{k} {v:.4g}" for k, v in record.items()), flush=True)


if __name__ == "__main__":
    main()
