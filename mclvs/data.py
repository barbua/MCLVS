"""Image lists, sign boxes and training augmentation.

A dataset is described by three files (see `annotations/` for MTSD):
  <images>.json   {"meta": {"classes": [...]}, "train": [item, ...], "val": [item, ...]}, where an item has the image
                  key, its label (class of the largest clean sign, 0 = no sign) and the size and center of that sign;
  <targets>.json  {"meta": {"frame": [H, W]}, "train": {key: {"gt": [[y0, x0, y1, x1, class], ...],
                  "ignore": [[y0, x0, y1, x1], ...]}}, "val": {...}};
  <split>/{train,heldout,test}.csv   image keys. Training and held-out images come from "train", test images from "val".
The images are <data>/train/<key>.jpg and <data>/val/<key>.jpg.
"""

import csv
import json
import os
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

MTSD_IMAGES = "annotations/mtsd_images.json"
MTSD_TARGETS = "annotations/mtsd_targets.json"
FOLDER = {"train": "train", "heldout": "train", "test": "val"}


def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def letterbox(image, H=960, W=1280):
    """Resize a PIL image to fit H x W without changing the aspect ratio, and pad with zeros."""
    image = image.convert("RGB")
    s = min(W / image.width, H / image.height)
    size = max(1, round(image.width * s)), max(1, round(image.height * s))
    canvas = Image.new("RGB", (W, H))
    canvas.paste(image.resize(size, Image.BILINEAR), ((W - size[0]) // 2, (H - size[1]) // 2))
    return canvas


def to_input(images, device="cuda"):
    """uint8 images (H, W, 3), one or a list -> network input (B, 3, H, W) in [0, 1]."""
    if isinstance(images, np.ndarray):
        x = torch.from_numpy(images.copy()).permute(2, 0, 1)[None]
    else:
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
    return x.to(device).float() / 255.0


def read_keys(split_dir, name):
    with open(os.path.join(split_dir, name + ".csv"), newline="") as f:
        return [row["key"] for row in csv.DictReader(f)]


class SignDataset:
    """The items and boxes of one data partition."""

    def __init__(self, split_dir, data, images=MTSD_IMAGES, targets=MTSD_TARGETS):
        with open(images) as f:
            lists = json.load(f)
        with open(targets) as f:
            boxes = json.load(f)
        self.data, self.split_dir = data, split_dir
        self.classes = lists["meta"]["classes"]  # index 0 is the background
        self.frame = tuple(boxes["meta"]["frame"])  # (H, W) of the training images
        self.items, self.targets = {}, {}
        for part, folder in FOLDER.items():
            by_key = {it["key"]: it for it in lists[folder]}
            self.items[part] = [by_key[k] for k in read_keys(split_dir, part)]
            self.targets[part] = boxes[folder]

    def path(self, part, key):
        return os.path.join(self.data, FOLDER[part], key + ".jpg")

    def boxes(self, part):
        """Signs (n, 5), ignore regions (m, 4) and labels of every image of a part."""
        targets = [self.targets[part][it["key"]] for it in self.items[part]]
        gts = [torch.tensor(t["gt"], dtype=torch.float32).reshape(-1, 5) for t in targets]
        ignores = [torch.tensor(t["ignore"], dtype=torch.float32).reshape(-1, 4) for t in targets]
        return gts, ignores, [it["label"] for it in self.items[part]]

    def load(self, part, step=1):
        """An EvalSet with every step-th image of a part, in memory."""
        gts, ignores, labels = self.boxes(part)
        images = [load_rgb(self.path(part, it["key"])) for it in self.items[part][::step]]
        return EvalSet(images, gts[::step], ignores[::step], labels[::step], self.classes)


class EvalSet:
    """Images with their signs, ignore regions and image labels."""

    def __init__(self, images, gts, ignores, labels, classes):
        self.images, self.gts, self.ignores, self.labels, self.classes = images, gts, ignores, labels, classes
        counts = Counter(int(c) for g in gts for c in g[:, 4].tolist())
        self.frequent = [c for c, n in sorted(counts.items()) if n >= 10]  # classes with at least 10 signs
        self.rare = [c for c, n in sorted(counts.items()) if n < 10]

    def __len__(self):
        return len(self.gts)


# ------------------------------------------------------------------------------------- augmentation
def random_window(rng, H, W, h, w, center, size):
    """Corner of a random h x w window of an H x W image, which contains the sign if there is one."""
    if center is None:
        return rng.uniform(0, H - h), rng.uniform(0, W - w)
    half = size / 2 + 2
    ylo, yhi = max(0.0, center[0] + half - h), min(H - h, center[0] - half)
    xlo, xhi = max(0.0, center[1] + half - w), min(W - w, center[1] - half)
    y0, x0 = rng.uniform(ylo, max(ylo, yhi)), rng.uniform(xlo, max(xlo, xhi))
    return float(np.clip(y0, 0, H - h)), float(np.clip(x0, 0, W - w))


def item_rng(seed, index, epoch):
    """The augmentation is a function of the seed, the image index and the epoch."""
    return np.random.RandomState((seed * 1_000_003 + index * 7919 + epoch * 104729) % (2**31))


class TrainingImages:
    """Training images with a random zoom between 1 and zoom_max: a window that contains the sign is resized back to
    the full frame. Returns (image, index); `boxes` gives the transformed signs and ignore regions."""

    def __init__(self, dataset, seed=0, zoom_max=1.6):
        self.ds, self.items = dataset, dataset.items["train"]
        self.seed, self.epoch, self.zoom_max = seed, 0, zoom_max

    def __len__(self):
        return len(self.items)

    def params(self, i):
        """Zoom factor and window corner."""
        rng = item_rng(self.seed, i, self.epoch)
        H, W = self.ds.frame
        zoom = float(np.exp(rng.uniform(0, np.log(self.zoom_max))))
        it = self.items[i]
        return zoom, *random_window(rng, H, W, H / zoom, W / zoom, it["center"], it["sign_px"])

    def boxes(self, i):
        """A sign that is cut by the window becomes an ignore region."""
        zoom, y0, x0 = self.params(i)
        H, W = self.ds.frame
        target = self.ds.targets["train"][self.items[i]["key"]]
        signs, ignores = [], []
        for box in target["gt"] + target["ignore"]:
            b = [(box[0] - y0) * zoom, (box[1] - x0) * zoom, (box[2] - y0) * zoom, (box[3] - x0) * zoom]
            cut = [max(0.0, b[0]), max(0.0, b[1]), min(H, b[2]), min(W, b[3])]
            if cut[2] <= cut[0] or cut[3] <= cut[1]:
                continue
            visible = (cut[2] - cut[0]) * (cut[3] - cut[1]) / ((b[2] - b[0]) * (b[3] - b[1]))
            if len(box) == 5 and visible >= 0.999:
                signs.append(b + [box[4]])
            else:
                ignores.append(cut)
        return signs, ignores

    def batch_targets(self, indices, device):
        out = []
        for i in indices.tolist():
            signs, ignores = self.boxes(i)
            out.append(
                (
                    torch.tensor(signs, device=device, dtype=torch.float32).reshape(-1, 5),
                    torch.tensor(ignores, device=device, dtype=torch.float32).reshape(-1, 4),
                )
            )
        return out

    def __getitem__(self, i):
        zoom, y0, x0 = self.params(i)
        H, W = self.ds.frame
        with Image.open(self.ds.path("train", self.items[i]["key"])) as im:
            im = im.convert("RGB").crop((x0, y0, x0 + W / zoom, y0 + H / zoom)).resize((W, H), Image.BILINEAR)
            return np.asarray(im, dtype=np.uint8), i


class Loader:
    """Shuffled batches (images (B, 3, H, W) uint8, second values), decoded ahead of time by a pool of threads."""

    def __init__(self, dataset, batch_size, workers=8, prefetch=4, seed=0):
        self.dataset, self.batch_size, self.prefetch = dataset, batch_size, prefetch
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.rng = np.random.RandomState(seed)

    def __iter__(self):
        order = self.rng.permutation(len(self.dataset))
        batches = deque(order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size))
        pending = deque()
        while batches or pending:
            while batches and len(pending) < self.prefetch:
                pending.append([self.pool.submit(self.dataset.__getitem__, int(i)) for i in batches.popleft()])
            images, values = zip(*[f.result() for f in pending.popleft()])
            x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
            yield (x.pin_memory() if torch.cuda.is_available() else x), torch.tensor(values, dtype=torch.long)
