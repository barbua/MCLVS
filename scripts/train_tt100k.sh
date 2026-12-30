#!/bin/bash
# Train and evaluate the TT100K models.
#   bash scripts/train_tt100k.sh [seed ...]
# The number of epochs is chosen so that each model sees about as many images as on MTSD.
set -e
tt=data/tt100k
lists="--split $tt/split --images $tt/images.json --targets $tt/targets.json --data $tt/images"
for seed in ${@:-0 1 2}; do
  for model in mc dense; do
    python scripts/train.py --model $model $lists --epochs 33 --eval_every 5 --seed $seed --out runs_tt100k/${model}_seed$seed
  done
  for model in yolov8s yolov8n; do
    python scripts/train_yolo.py --model $model $lists --yolo_data $tt/yolo --epochs 82 --seed $seed \
      --out runs_tt100k/${model}_seed$seed
  done
  python scripts/evaluate_tt100k.py --seed $seed
done
