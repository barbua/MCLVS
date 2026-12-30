"""Reimplementation of DC-YOLOv8 (Lou et al., "DC-YOLOv8: Small-Size Object Detection Algorithm Based on Camera
Sensor", Electronics 2023, 12, 2323) for Ultralytics.

The authors released no code. The design follows Figures 2, 4 and 5 and Sections 3.1-3.3 of their paper;
docs/dc_yolov8_design_notes.md lists what the paper specifies and what was chosen here. The output of the first MDC
module is also max-pooled and concatenated into the neck at three levels (dc_yolov8s.yaml).
"""

import inspect
import os
import re
import sys
import textwrap

import torch
import torch.nn as nn
import ultralytics.nn.tasks as tasks
from ultralytics.nn.modules import Conv, DWConv

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dc_yolov8s.yaml")
# layers of yolov8s.yaml that are unchanged: index there -> index in dc_yolov8s.yaml
UNCHANGED = {0: 0, 2: 2, 4: 4, 6: 6, 8: 8, 9: 9, 10: 13, 11: 14, 12: 15, 13: 16, 22: 25}


class MDC(nn.Module):
    """Downsampling (Fig. 2): depth-wise convolution, convolution and max pooling in parallel, then a 1x1 fusion.

    Replaces the stride-2 convolutions after the stem.
    """

    def __init__(self, c1, c2):
        super().__init__()
        c = c2 // 2
        self.cv1 = Conv(c1, c, 1, 1)
        self.dw = DWConv(c, c, 3, 2)
        self.cv = Conv(c, c, 3, 2)
        self.mp = nn.MaxPool2d(2, 2)
        self.out = Conv(3 * c, c2, 1, 1)

    def forward(self, x):
        y = self.cv1(x)
        return self.out(torch.cat([self.dw(y), self.cv(y), self.mp(y)], 1))


class DCBlock(nn.Module):
    """Basic block (Fig. 4c): a depth-wise and a normal convolution in parallel."""

    def __init__(self, c1, c):
        super().__init__()
        self.cv1 = Conv(c1, c, 1, 1)
        self.dw = DWConv(c, c, 3, 1)
        self.cv = Conv(c, c, 3, 1)
        self.out = Conv(2 * c, c, 1, 1)

    def forward(self, x):
        y = self.cv1(x)
        return self.out(torch.cat([self.dw(y), self.cv(y)], 1))


class DCStack(nn.Module):
    """DC structure (Fig. 4b): four blocks with dense connections. Replaces the three C2f in front of the head."""

    def __init__(self, c1, c2):
        super().__init__()
        c = c2 // 2
        self.d1, self.d2 = DCBlock(c1, c), DCBlock(c, c)
        self.p1 = Conv(2 * c, c, 1, 1)
        self.d3 = DCBlock(c, c)
        self.p2 = Conv(3 * c, c, 1, 1)
        self.d4 = DCBlock(c, c)
        self.out = Conv(4 * c, c2, 1, 1)

    def forward(self, x):
        y1 = self.d1(x)
        y2 = self.d2(y1)
        y3 = self.d3(self.p1(torch.cat([y1, y2], 1)))
        y4 = self.d4(self.p2(torch.cat([y1, y2, y3], 1)))
        return self.out(torch.cat([y1, y2, y3, y4], 1))


def _register():
    """Make the modules known to Ultralytics' model parser, which has no extension point: they are added to its set of
    modules whose channels are scaled by the model width."""
    if hasattr(tasks, "MDC"):
        return
    for module in (MDC, DCBlock, DCStack):
        setattr(tasks, module.__name__, module)
    source = inspect.getsource(tasks.parse_model)
    source, n = re.subn(r"base_modules = frozenset\(\s*\{", r"\g<0> MDC, DCBlock, DCStack,", textwrap.dedent(source))
    assert n == 1, "Ultralytics' parse_model has changed; use the version in requirements.txt"
    exec(compile(source, tasks.__file__, "exec"), tasks.__dict__)
    # the released checkpoints refer to these classes as members of a top-level module
    sys.modules.setdefault("dc_yolov8", sys.modules[__name__])


_register()


def make_initial_checkpoint(coco_weights, out):
    """DC-YOLOv8s with the COCO weights of YOLOv8s in the unchanged layers. Returns the number of copied tensors."""
    model = tasks.DetectionModel(CONFIG, nc=80, verbose=False)
    source, _ = tasks.load_checkpoint(coco_weights)
    state, copied = model.state_dict(), 0
    for k, v in source.float().state_dict().items():
        prefix, layer, rest = k.split(".", 2)
        if prefix != "model" or int(layer) not in UNCHANGED:
            continue
        target = f"model.{UNCHANGED[int(layer)]}.{rest}"
        if target in state and state[target].shape == v.shape:
            state[target] = v.clone()
            copied += 1
    model.load_state_dict(state)
    model.args = getattr(source, "args", {})
    torch.save({"model": model, "train_args": {}, "date": None, "version": "dc_yolov8 init"}, out)
    return copied
