#!/usr/bin/env python
"""Train an image-label model: attention sampling (ats) or the position-scale mixture (mixture).

    python scripts/train_image_label.py --model ats --trunk dinov3 --split splits/mtsd_sp0 --out runs/ats_dinov3_sp0

The first stage computes exact sums over all windows on crops around the largest signs of each class; the second stage
samples windows on all complete training images. evaluate_image_label.py selects the checkpoint.
"""

import argparse
import os
import time

import numpy as np
import torch

from mclvs.data import Loader, SignDataset
from mclvs.image_label import MODELS, LabeledImages, SignCrops, checkpoint_path
from mclvs.runs import save_checkpoint, update_run, write_json

STAGE1_EPOCHS = {"ats": 100, "mixture": 60}
STAGE1_PAN = {"ats": 40, "mixture": 6}  # px
BATCH_SIZE = {"ats": 32, "mixture": 8}  # second stage


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--trunk", choices=("dinov3", "yolov8s"), required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/mtsd")
    ap.add_argument("--stage1_epochs", type=int, help="default: 100 for ats, 60 for mixture")
    ap.add_argument("--epochs", type=int, default=300, help="epochs of the second stage")
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--max_steps", type=int, help="stop every epoch after this many steps (for tests)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def train(model, images, epochs, batch_size, lr, loss_fn, args, after_epoch=None):
    labels = torch.tensor([it["label"] for it in images.items], device="cuda")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    loader = Loader(images, batch_size, args.workers, seed=args.seed)
    history = []
    model.train()
    for epoch in range(1, epochs + 1):
        images.epoch = epoch - 1
        start, total, wrong, n, steps = time.time(), 0.0, 0, 0, 0
        for batch, indices in loader:
            x, y = batch.cuda(non_blocking=True).float() / 255.0, labels[indices.cuda()]
            loss, scores = loss_fn(x, y, indices.tolist())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            total += loss.item() * len(y)
            wrong += int((scores.argmax(1) != y).sum())
            n, steps = n + len(y), steps + 1
            if steps == args.max_steps:
                break
        history.append({"epoch": epoch, "loss": total / n, "error": wrong / n, "seconds": time.time() - start})
        print("  ".join(f"{k} {v:.4g}" for k, v in history[-1].items()), flush=True)
        if after_epoch:
            after_epoch(epoch, history)
    return history


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dataset = SignDataset(args.split, args.data)
    model = MODELS[args.model](len(dataset.classes), args.trunk).cuda()
    os.makedirs(args.out, exist_ok=True)
    training = {k: getattr(args, k) for k in ("trunk", "stage1_epochs", "epochs", "seed")}
    update_run(args.out, model=args.model, split=args.split, training=training)

    crops = SignCrops(dataset, zoom=args.model == "mixture", seed=args.seed)
    print(f"stage 1: {len(crops)} crops")
    model.pan_pixels = STAGE1_PAN[args.model]
    epochs = args.stage1_epochs or STAGE1_EPOCHS[args.model]
    train(model, crops, epochs, 8, 1e-3, lambda x, y, i: model.first_stage_loss(x, y, [crops.sign(j) for j in i]), args)

    images = LabeledImages(dataset)
    print(f"stage 2: {len(images)} images")
    del model.pan_pixels  # back to the default of the class
    counts = np.bincount([it["label"] for it in images.items], minlength=len(dataset.classes))
    weights = torch.tensor(len(images) / (len(counts) * counts), dtype=torch.float32, device="cuda")

    def save(epoch, history):
        write_json(os.path.join(args.out, "history.json"), history)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(model, checkpoint_path(args.out, epoch))

    train(
        model, images, args.epochs, BATCH_SIZE[args.model], 3e-4, lambda x, y, _: model.loss(x, y, weights), args, save
    )


if __name__ == "__main__":
    main()
