#!/bin/bash
# Train and evaluate every model of the paper on the five MTSD partitions. Finished runs are skipped.
#   bash scripts/train_all.sh [partition ...]
# On an RTX 3090 a run takes between 2.5 and 5 hours, so select the lines you need.
set -e
for k in ${@:-0 1 2 3 4}; do
  split=splits/mtsd_sp$k

  window() {  # name, model, trunk
    [ -f runs/$1_sp$k/done ] && return
    python scripts/train.py --model $2 --trunk $3 --split $split --out runs/$1_sp$k
    python scripts/evaluate.py runs/$1_sp$k
    touch runs/$1_sp$k/done
  }
  window mc_yolov8s              mc            yolov8s
  window mc_yolov8s_frozen       mc            yolov8s_frozen
  window mc_dinov3               mc            dinov3
  window mc_dinov3_stride4       mc            dinov3_stride4
  window dense_yolov8s           dense         yolov8s
  window hybrid_yolov8s          hybrid        yolov8s
  window mc_yolov8s_1scale       mc_1scale     yolov8s
  window mc_yolov8s_1scale_dense dense_1scale  yolov8s
  window mc_dinov3_1scale        mc_1scale     dinov3
  window mc_dinov3_1scale_dense  dense_1scale  dinov3

  yolo_data=data/yolo_mtsd_sp$k
  [ -d $yolo_data ] || python scripts/data/make_yolo_dataset.py --split $split --out $yolo_data
  yolo() {  # name, options
    [ -f runs/$1_sp$k/done ] && return
    python scripts/train_yolo.py "${@:2}" --split $split --yolo_data $yolo_data --out runs/$1_sp$k
    python scripts/evaluate.py runs/$1_sp$k
    touch runs/$1_sp$k/done
  }
  yolo yolov8n          --model yolov8n
  yolo yolov8s          --model yolov8s
  yolo yolov8s_freeze5  --model yolov8s --freeze 5
  yolo yolov8s_freeze10 --model yolov8s --freeze 10
  yolo dc_yolov8s       --model dc_yolov8s

  if [ ! -f runs/faster_rcnn_sp$k/done ]; then
    python scripts/train_faster_rcnn.py --split $split --out runs/faster_rcnn_sp$k
    python scripts/evaluate.py runs/faster_rcnn_sp$k
    touch runs/faster_rcnn_sp$k/done
  fi

  for model in ats mixture; do for trunk in dinov3 yolov8s; do
    run=runs/${model}_${trunk}_sp$k
    [ -f $run/done ] && continue
    python scripts/train_image_label.py --model $model --trunk $trunk --split $split --out $run
    python scripts/evaluate_image_label.py $run
    touch $run/done
  done; done
done
