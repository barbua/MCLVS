# Small speed-limit sign detection with a learned distribution over position and scale

Code, data lists, trained weights and per-image results of the paper *Compact Detection of Small Speed-Limit Signs with
a Learned Distribution over Position and Scale* (Adrian Barbu; under review at *Electronics*).

The position and the size of a detection window are latent variables. A small network predicts their distribution from
three coarse feature maps of the image. A second small network classifies and refines only the windows that this
distribution selects: N Monte Carlo samples, or the most probable ones. MC-YOLOv8s uses the first five layers of YOLOv8s
as its backbone, MC-DINOv3 the first stages of a frozen DINOv3 ConvNeXt-L.

30 classes of the Mapillary Traffic Sign Dataset (MTSD), 646 test images, mean over five training / held-out partitions:

| Model | mAP@0.5 | mAP@0.5:0.95 | Parameters |
|---|---|---|---|
| MC-YOLOv8s, 128 samples | 0.942 ± 0.009 | 0.750 | 0.69 M |
| MC-YOLOv8s, 512 most probable windows | 0.950 ± 0.013 | 0.757 | 0.69 M |
| Dense 5-scale model (every window) | 0.961 ± 0.011 | 0.771 | 0.57 M |
| MC-DINOv3, 128 samples | 0.930 ± 0.011 | 0.725 | 4.25 M |
| YOLOv8n | 0.942 ± 0.006 | 0.790 | 3.15 M |
| YOLOv8s | 0.953 ± 0.010 | 0.811 | 11.1 M |

## Installation

```bash
pip install -r requirements.txt     # the versions used for the paper, with Python 3.14
pip install -e .
```

Run all commands from the root of the repository. Training and inference need an NVIDIA GPU (an RTX 3090 was used).

Pretrained backbones are not included:

* **YOLOv8**: put the COCO weights `yolov8s.pt` and `yolov8n.pt` of [Ultralytics](https://github.com/ultralytics/ultralytics)
  in `weights/yolo/`. `yolov8s.pt` is also needed to load MC-YOLOv8s and the dense and hybrid models.
* **DINOv3**: get the [code](https://github.com/facebookresearch/dinov3) and the ConvNeXt-L weights, and set
  ```bash
  export DINOV3_REPO=/path/to/dinov3
  export DINOV3_WEIGHTS=/path/to/dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth
  ```

The trained weights and the saved detections are attached to the GitHub release. Unzip the files in the root of the
repository; `MANIFEST.csv` lists every checkpoint with its SHA-256.

| Release file | Content |
|---|---|
| `MCLVS_weights_window.zip` | MC-YOLOv8s, MC-DINOv3, the dense and hybrid models, and the ablations |
| `MCLVS_weights_yolo.zip` | YOLOv8n, YOLOv8s (also with frozen layers), DC-YOLOv8s (our reimplementation) |
| `MCLVS_weights_faster_rcnn.zip` | Faster R-CNN R101-FPN |
| `MCLVS_weights_image_label.zip` | Models trained with image labels |
| `MCLVS_weights_tt100k.zip` | Models trained on Tsinghua-Tencent 100K |
| `MCLVS_detections.zip` | Detections of every test image |

## Detect signs in an image

```bash
python scripts/detect.py street.jpg --run runs/mc_yolov8s_sp0 --config mc@128
```

prints the class, score and box of each sign and saves the image with the boxes in `out/detect/`. In Python:

```python
import numpy as np
from PIL import Image

from mclvs.data import letterbox, to_input
from mclvs.runs import load_model
from mclvs.selection import select_and_detect

model = load_model("runs/mc_yolov8s_sp0", n_classes=31)
x = to_input(np.asarray(letterbox(Image.open("street.jpg"))))  # 960 x 1280
d = select_and_detect(model, x, T=0.5, config="mc@128", seed=0)
print(d["boxes"], d["scores"], d["classes"])  # y0, x0, y1, x1; classes as in annotations/mtsd_classes.csv
```

## Where things are

| Path | Content |
|---|---|
| `mclvs/detector.py`, `losses.py` | The window detectors and their training losses |
| `mclvs/selection.py` | Window selection: sampling, most probable windows, and the alternatives compared in the paper |
| `mclvs/image_label.py` | Attention sampling (ATS) and the position-scale mixture, trained with image labels |
| `mclvs/dc_yolov8.py`, `yolo.py`, `faster_rcnn.py` | Baselines |
| `mclvs/data.py`, `metrics.py`, `results.py`, `runs.py` | Data, metrics, bootstrap, checkpoints |
| `scripts/` | One script per task; each explains its use with `--help` |
| `annotations/` | Image lists, sign boxes and classes, derived from MTSD |
| `splits/` | Image keys of the five MTSD partitions and of TT100K |
| `runs/`, `runs_tt100k/` | Settings (`run.json`) and training curves of every model |
| `results/` | Results of every model, see [results/README.md](results/README.md) |

Runs are named `<model>_sp<partition>`; `_1scale` marks the ablations with a single window size.

## Reproduce the numbers without a GPU

The first command needs only this repository, the others also `MCLVS_detections.zip`.

```bash
python scripts/summarize_results.py --per_partition            # main table
python scripts/bootstrap.py --out out/bootstrap                # confidence intervals on the test set
python scripts/score_full_validation.py --out out/full_val     # complete MTSD validation split
python scripts/bootstrap_tt100k.py --out out/tt100k_18px.csv   # TT100K; needs its annotations, see below
```

## Data

**MTSD.** Request the fully annotated set from [Mapillary](https://www.mapillary.com/dataset/trafficsign), which sends
download links for the annotations and the image archives. The lists and boxes are already in `annotations/`, so only the
images are needed; `fetch_mtsd.py` reads them directly from the links, or from downloaded archives:

```bash
python scripts/data/fetch_mtsd.py --archives TRAIN0 TRAIN1 TRAIN2 VAL --out data/mtsd
```

`scripts/data/select_images.py` rebuilds the lists from the official annotations. MTSD's test annotations are not
public, so our test images come from its validation split. The complete validation split (5,320 images) is prepared with
`scripts/data/build_full_validation.py`.

**TT100K.** Download the 2021 release of [Tsinghua-Tencent 100K](https://cg.cs.tsinghua.edu.cn/traffic-sign/) and run

```bash
python scripts/data/build_tt100k.py --zip tt100k_2021.zip --out data/tt100k
```

## Train and evaluate

```bash
python scripts/train.py --model mc --trunk yolov8s --split splits/mtsd_sp0 --out runs/new_sp0
python scripts/evaluate.py runs/new_sp0 --out out/mtsd
```

`--model` is `mc`, `dense`, `hybrid`, `mc_1scale` or `dense_1scale`; `--trunk` is `yolov8s` (fine-tuned),
`yolov8s_frozen`, `dinov3` or `dinov3_stride4`. [scripts/train_all.sh](scripts/train_all.sh) has the commands for all
models of the paper and [scripts/train_tt100k.sh](scripts/train_tt100k.sh) those for TT100K. Each run takes 2.5 to 5
hours on an RTX 3090.

The checkpoint, the sampling temperature and the score thresholds are always chosen on held-out training images. With
the released weights, `evaluate.py` gives the published accuracy up to the last digits, which depend on the GPU and the
library versions. Training again gives a different model; expect a variation similar to that between the partitions.

| Task | Script |
|---|---|
| Compare window-selection and scale rules | `evaluate.py --configs mc@128:5,wor@m128:5,top_sparse@m128,oracle@128:2` |
| Number of samples, calibration of the scale, zoomed features | `analyze_proposals.py` |
| Latency, FLOPs, memory, energy | `measure_cost.py` |
| Window classification with frozen backbones | `probe_backbone.py` |
| Complete MTSD validation split | `evaluate_full_validation.py`, then `score_full_validation.py` |
| TT100K | `evaluate_tt100k.py`, `bootstrap_tt100k.py` |
| Models trained with image labels | `train_image_label.py`, `evaluate_image_label.py` |

## License

The code and the trained weights are released under the [GNU Affero General Public License v3.0](LICENSE), with these
exceptions and conditions:

* The files derived from the annotations of MTSD (`annotations/`, `splits/mtsd_*`) are shared under CC BY-NC-SA, the
  license of the dataset.
* The YOLO models and the backbone of MC-YOLOv8s build on [Ultralytics](https://github.com/ultralytics/ultralytics)
  (AGPL-3.0).
* DINOv3 is not included and has its own license.

[THIRD_PARTY.md](THIRD_PARTY.md) lists all third-party material.
