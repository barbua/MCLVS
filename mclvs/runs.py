"""Trained models on disk.

A run directory holds the checkpoints and `run.json`:
  model        a kind of `detector.KINDS`, "yolo" or "faster_rcnn"
  split        directory of the image lists that the model was trained with
  checkpoint   the checkpoint with the best held-out mAP@0.5, relative to the run directory; epoch: its epoch
  T            sampling temperature chosen on the held-out images (Monte Carlo models)
  training     the training settings
"""

import json
import os

import torch

from .detector import KINDS, WindowDetector


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, value):
    with open(path, "w") as f:
        json.dump(value, f, indent=1)


def read_run(run):
    return read_json(os.path.join(run, "run.json"))


def update_run(run, **values):
    path = os.path.join(run, "run.json")
    info = read_json(path) if os.path.exists(path) else {}
    write_json(path, info | values)


def save_checkpoint(model, path):
    """The weights, without those of a frozen trunk."""
    state = model.state_dict()
    if not model.feature.finetune:
        state = {k: v for k, v in state.items() if not k.startswith("feature.trunk")}
    torch.save(state, path)


def load_checkpoint(model, path, frozen="feature.trunk"):
    """Load a checkpoint, which may leave out the weights of the frozen trunk."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if frozen not in k]
    assert not missing and not unexpected, (missing, unexpected)


def load_model(run, n_classes, checkpoint=None, device="cuda", half=False):
    """The model of a run, in evaluation mode, with a `detect` method; half: 16-bit weights for YOLO."""
    info = read_run(run)
    path = os.path.join(run, checkpoint or info["checkpoint"])
    if info["model"] == "yolo":
        from .yolo import YoloDetector

        return YoloDetector(path, device, half)
    if info["model"] == "faster_rcnn":
        from .faster_rcnn import FasterRCNNDetector

        model = FasterRCNNDetector(n_classes, pretrained=False)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    else:
        assert info["model"] in KINDS, info["model"]
        settings = {k: info["training"][k] for k in ("trunk", "trunk_weights", "patch")}
        model = WindowDetector(n_classes, info["model"], **settings)
        load_checkpoint(model, path)
    return model.to(device).eval()


def samples_of(config):
    """The number of samples of a rule `mc@N`, or None for `all`: the rules of the models without selection.py."""
    if config == "all":
        return None
    assert config.startswith("mc@"), f"{config} needs a 5-scale Monte Carlo model"
    return int(config[3:])
