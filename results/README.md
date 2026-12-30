# Results

In all tables, a window-selection rule (`config`) is written as in `mclvs/selection.py`: `mc@128` draws 128 samples,
`top@512` evaluates the 512 most probable windows, `all` every window.

`mtsd/<run>/`: test set of 646 images

| File | Content |
|---|---|
| `summary.csv` | One row per rule and random draw: accuracy, image error, size bands and windows per image. `tau` is the score threshold and `T` the sampling temperature; both were chosen on held-out images. |
| `signs.csv.gz` | One row per rule, draw and sign: best IoU with an evaluated window and with a detection |
| `image_errors.json` | Models trained with image labels |
| `calibration.npz`, `scale_by_size.csv`, `zoomed_features.csv`, `sample_budget.csv` | Output of `analyze_proposals.py` |
| `dets_<rule>_d<draw>.pt` | Detections, in `MCLVS_detections.zip` |

For the 1-scale models and `mc_dinov3_stride4`, only `mAP50` was recorded for each draw; the other columns are means
over the draws. The paper uses the first five draws of `mc@128`; further draws were made to measure the variation.

| Path | Content |
|---|---|
| `bootstrap/` | Differences in mAP@0.5 on the test set with 95% intervals (`bootstrap.py`) |
| `full_val/signs_from_20px/`, `full_val/all_sizes/` | Complete MTSD validation split, with signs of at least 20 px or of any size (`score_full_validation.py`) |
| `tt100k/seed<k>/` | TT100K: held-out selection, test accuracy, bootstrap (`evaluate_tt100k.py`) |
| `tt100k/bootstrap_*.csv` | The same over the three seeds, for signs of at least 18 px or of any size (`bootstrap_tt100k.py`) |
| `cost/` | Latency, FLOPs, memory and energy per image on an RTX 3090 |
| `probes/all.csv` | Window classification with frozen backbones, one row per partition (`probe_backbone.py`) |
