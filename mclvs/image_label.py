"""Models trained with image labels only, without boxes in the main training stage.

AttentionSampling is a port of ATS (Katharopoulos and Fleuret, "Processing Megapixel Images with Deep Attention-Sampling
Models", ICML 2019) with a frozen pretrained trunk: a small network computes an attention distribution on the image
resized by 0.3, and the class is predicted from the mean feature of 100 px patches sampled from it.

ScaleMixture samples a position and a window size, and the class probability is the mixture
    p(y | x) = sum_kij p(i, j) q(k | i, j) p(y | window kij).

Both start from a first stage on 480x640 crops, in which the sums over all windows are computed exactly.
"""

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .anchors import SCALES, WINDOW
from .data import item_rng, random_window
from .layers import ImageLinearTransform, L2Normalize, extract_patches, keras_init
from .trunks import DinoTrunk, YoloTrunk

VIEW = 0.3  # resize factor of the view that the attention network sees
RECEPTIVE_FIELD = 9  # of the attention network, in pixels of the view
SMOOTH = 1e-4  # weight of the uniform distribution in p(i, j)
ENTROPY = 1e-4  # weight of the entropy bonus of p(i, j)
CONTEXT = 3  # q(k | i, j) is predicted from the 90 px window at the cell
SIGN_SIZE = 36.0  # median sign size, px: the size at which a sign fits the 64 px window best


# ------------------------------------------------------------------------------------ crops of the first stage
def largest_signs(items, n_classes, per_class):
    """The images with the largest signs of each class, and one background image for every three of them."""
    out = []
    for c in range(1, n_classes):
        out += sorted((it for it in items if it["label"] == c), key=lambda it: -it["sign_px"])[:per_class]
    background = sorted((it for it in items if it["label"] == 0), key=lambda it: it["key"])
    return out + background[: len(out) // 3]


class SignCrops:
    """480x640 crops at random positions that contain the sign; with zoom, the sign size is log-uniform in 18-72 px."""

    H, W = 480, 640

    def __init__(self, dataset, zoom, seed=0, per_class=100):
        self.ds, self.zoom, self.seed, self.epoch = dataset, zoom, seed, 0
        self.items = largest_signs(dataset.items["train"], len(dataset.classes), per_class)

    def __len__(self):
        return len(self.items)

    def params(self, i):
        rng, it = item_rng(self.seed, i, self.epoch), self.items[i]
        H, W = self.ds.frame
        if not self.zoom:
            y0, x0 = random_window(rng, H, W, self.H, self.W, it["center"], it["sign_px"])
            return 1.0, round(y0), round(x0)
        if it["center"] is None:
            r = np.exp(rng.uniform(np.log(0.5), np.log(2.0)))
        else:
            r = np.exp(rng.uniform(np.log(18), np.log(72))) / it["sign_px"]
        r = float(np.clip(r, max(self.H / H, self.W / W), 4.0))
        return r, *random_window(rng, H, W, self.H / r, self.W / r, it["center"], it["sign_px"])

    def sign(self, i):
        """Center and size of the sign in the crop, or None."""
        it = self.items[i]
        if it["center"] is None:
            return None
        r, y0, x0 = self.params(i)
        return (it["center"][0] - y0) * r, (it["center"][1] - x0) * r, it["sign_px"] * r

    def __getitem__(self, i):
        r, y0, x0 = self.params(i)
        with Image.open(self.ds.path("train", self.items[i]["key"])) as im:
            im = im.convert("RGB").crop((x0, y0, x0 + self.W / r, y0 + self.H / r))
            return np.asarray(im.resize((self.W, self.H), Image.BILINEAR), dtype=np.uint8), i


class LabeledImages:
    """The complete training images."""

    def __init__(self, dataset):
        self.ds, self.items = dataset, dataset.items["train"]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        with Image.open(self.ds.path("train", self.items[i]["key"])) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8), i


# --------------------------------------------------------------------------------------------- building blocks
def random_pan(x, pixels, p=0.8):
    """Shift a fraction p of the images by up to `pixels` in each direction; returns the images and the shifts."""
    B, _, H, W = x.shape
    shifts = torch.randint(-pixels, pixels + 1, (B, 2)) * (torch.rand(B, 1) < p)
    out = torch.zeros_like(x)
    for b, (dy, dx) in enumerate(shifts.tolist()):
        h, w = H - abs(dy), W - abs(dx)
        y, x0 = max(0, dy), max(0, dx)
        ys, xs = max(0, -dy), max(0, -dx)
        out[b, :, y : y + h, x0 : x0 + w] = x[b, :, ys : ys + h, xs : xs + w]
    return out, shifts


def attention_network(pool):
    """Four 3x3 convolutions without padding and max pooling: a logit for every cell."""
    return keras_init(
        nn.Sequential(
            nn.Conv2d(3, 8, 3),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3),
            nn.ReLU(),
            nn.Conv2d(32, 1, 3),
            nn.MaxPool2d(pool),
        )
    )


def cell_distribution(network, view):
    """p(i, j): (B, h, w)."""
    logits = network(view)[:, 0]
    p = torch.softmax(logits.flatten(1), -1)
    return (p * (1 - SMOOTH) + SMOOTH / p.shape[1]).view_as(logits)


def negative_entropy(p):
    return ENTROPY * (p * torch.log(p + 1e-6)).sum() / len(p)


def expectation(p, values):
    """Monte Carlo estimate of E[values] from samples (B, N) with probabilities p.

    The value is the mean of the samples; the gradient with respect to p is that of the score-function estimator.
    """
    ratio = (p / p.detach())[..., None]
    return (ratio * values).mean(1)


class ImageLabelModel(nn.Module):
    """Common parts: augmentation, attention view, geometry of the cells and the frozen trunk."""

    pan_pixels = 0

    def __init__(self, n_classes, trunk, stride, dim):
        super().__init__()
        assert trunk in ("dinov3", "yolov8s"), trunk
        self.linear_transform = ImageLinearTransform()
        self.feature = DinoTrunk(stride) if trunk == "dinov3" else YoloTrunk(n_layers=5 if stride == 8 else 3)
        self.l2 = L2Normalize()
        self.classifier = keras_init(nn.Linear(dim, n_classes))

    def views(self, x):
        """The augmented image, its 0.3x view and the shifts of the augmentation."""
        x = self.linear_transform(x)
        shifts = torch.zeros(len(x), 2)
        if self.training:
            x, shifts = random_pan(x, self.pan_pixels)
        size = [int(s * VIEW) for s in x.shape[-2:]]
        return x, F.interpolate(x, size=size, mode="bilinear", align_corners=False), shifts

    def cells(self, grid, image, view):
        """Centers (h, w, 2) of the cells in image pixels, and the distance between them."""
        device = image.device
        g, lo, hi = (
            torch.tensor(s, dtype=torch.float32, device=device) for s in (grid, view.shape[-2:], image.shape[-2:])
        )
        scale = hi / lo
        steps = (lo - RECEPTIVE_FIELD) * scale / g
        axes = [
            RECEPTIVE_FIELD / 2 * scale[d] + torch.arange(grid[d], device=device) * steps[d] + steps[d] / 2
            for d in range(2)
        ]
        return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1), steps


# ------------------------------------------------------------------------------------------------------ models
class AttentionSampling(ImageLabelModel):
    """ATS with `samples` patches drawn with replacement."""

    PATCH = 100
    samples = 5
    pan_pixels = 100

    def __init__(self, n_classes, trunk="dinov3"):
        super().__init__(n_classes, trunk, stride=8, dim=256)
        self.attention = attention_network(pool=8)
        self.head = keras_init(nn.Sequential(nn.Conv2d(self.feature.out_channels, 256, 1), nn.GELU()))

    def patch_features(self, image, centers):
        """Unit features (B, N, 256) of the patches at centers (B, N, 2), aligned with the pixel grid."""
        half = self.PATCH / 2
        centers = torch.round(centers - half) + half
        patches = extract_patches(image, centers, torch.full_like(centers, self.PATCH), self.PATCH)
        z = self.feature.pooled(patches.flatten(0, 1)).float()
        return self.l2(self.head(z).mean((2, 3))).unflatten(0, centers.shape[:2])

    def forward(self, x):
        """Class logits and p(i, j)."""
        image, view, _ = self.views(x)
        p = cell_distribution(self.attention, view)
        cell = torch.multinomial(p.flatten(1), self.samples, replacement=True)
        centers = self.cells(p.shape[1:], image, view)[0].flatten(0, 1)[cell]
        feats = self.patch_features(image, centers)
        return self.classifier(expectation(p.flatten(1).gather(1, cell), feats)), p

    def forward_all(self, x):
        """The same with the exact expectation over all cells."""
        image, view, _ = self.views(x)
        p = cell_distribution(self.attention, view)
        centers = self.cells(p.shape[1:], image, view)[0].flatten(0, 1).expand(len(x), -1, -1)
        return self.classifier((p.flatten(1)[..., None] * self.patch_features(image, centers)).sum(1)), p

    def _loss(self, logits, p, y, weights):
        decay = 1e-5 * sum((self.attention[i].weight ** 2).sum() for i in (0, 2, 4))
        loss = (F.cross_entropy(logits, y, reduction="none") * weights[y]).mean()
        return loss + negative_entropy(p) + decay, logits

    def first_stage_loss(self, x, y, signs):
        return self._loss(*self.forward_all(x), y, torch.ones(self.classifier.out_features, device=x.device))

    def loss(self, x, y, weights):
        """The loss with class weights, and the scores of the classes."""
        return self._loss(*self(x), y, weights)


class ScaleMixture(ImageLabelModel):
    """Mixture over positions and window sizes with `samples` draws of (k, i, j)."""

    samples = 16
    pan_pixels = 6
    floor = 0.2  # weight of the uniform distribution in the proposal of the scale
    chunk = 4096

    def __init__(self, n_classes, trunk="dinov3"):
        super().__init__(n_classes, trunk, stride=4, dim=128)
        dim = self.feature.out_channels
        scale_mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, len(SCALES)))
        self.attention = nn.ModuleDict({"pos": attention_network(pool=4), "scale_mlp": scale_mlp})
        self.head = keras_init(
            nn.Sequential(
                nn.Conv2d(dim, 64, 3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(64, 64, 3, stride=2, padding=1),
                nn.GELU(),
                nn.Flatten(),
                nn.Linear(64 * 16, 128),
                nn.GELU(),
            )
        )
        self.register_buffer("sides", WINDOW * torch.tensor(SCALES), persistent=False)

    def trunk_maps(self, image, centers, sides):
        """Trunk features (B * N, C, 16, 16) of the windows with the given centers (B, N, 2) and sides (B, N)."""
        sizes = sides[..., None].expand(-1, -1, 2)
        return self.feature.pooled(extract_patches(image, centers, sizes, WINDOW).flatten(0, 1))

    def log_q(self, context_maps):
        """log q(k | i, j) from the features of the context window at each cell."""
        return torch.log_softmax(self.attention["scale_mlp"](context_maps.float().mean((-2, -1))), -1)

    def class_probs(self, maps):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=maps.is_cuda):
            f = self.head(maps)
        return torch.softmax(self.classifier(self.l2(f.float())), -1)

    def _sample(self, x):
        image, view, _ = self.views(x)
        B, N = len(x), self.samples
        p = cell_distribution(self.attention["pos"], view)
        cell = torch.multinomial(p.flatten(1), N, replacement=True)
        centers = self.cells(p.shape[1:], image, view)[0].flatten(0, 1)[cell]
        context = self.trunk_maps(image, centers, self.sides[CONTEXT].expand(B, N))
        log_q = self.log_q(context).view(B, N, -1)
        q = (1 - self.floor) * log_q.exp() + self.floor / len(SCALES)
        k = torch.multinomial(q.detach().flatten(0, 1), 1).view(B, N)
        maps = self.trunk_maps(image, centers, self.sides[k])
        maps = torch.where((k == CONTEXT).view(-1, 1, 1, 1), context, maps)
        probs = self.class_probs(maps).view(B, N, -1)
        prior = p.flatten(1).gather(1, cell) * q.gather(2, k[..., None])[..., 0]
        return expectation(prior, probs), p, probs, log_q.gather(2, k[..., None])[..., 0]

    def forward(self, x):
        """Class probabilities and p(i, j)."""
        return self._sample(x)[:2]

    def loss(self, x, y, weights):
        """Weighted negative log likelihood, and an EM loss that fits q to the posterior of the scale."""
        P, p, probs, log_q = self._sample(x)
        nll = F.nll_loss(torch.log(P.clamp_min(1e-7)), y, reduction="none")
        posterior = probs.detach()[torch.arange(len(y), device=y.device), :, y]
        posterior = posterior / posterior.sum(1, keepdim=True).clamp_min(1e-12)
        em = -(posterior * log_q).sum(1)
        return ((nll + em) * weights[y]).mean() + negative_entropy(p), P

    def first_stage_loss(self, x, y, signs):
        """The same losses with exact sums over all windows, and the window loss, which uses the sign boxes."""
        image, view, shifts = self.views(x)
        p = cell_distribution(self.attention["pos"], view)
        B, (h, w), S = len(x), p.shape[1:], len(SCALES)
        grid, steps = self.cells((h, w), image, view)
        centers = grid.view(1, 1, -1, 2).expand(1, S, -1, -1).flatten(1, 2)
        sides = self.sides.view(1, S, 1).expand(1, S, h * w).flatten(1)
        maps = []
        for b in range(B):
            parts = zip(centers.split(self.chunk, 1), sides.split(self.chunk, 1))
            maps.append(torch.cat([self.trunk_maps(image[b : b + 1], c, s) for c, s in parts]))
        maps = torch.stack(maps)  # (B, S * h * w, C, 16, 16)
        context = maps[:, CONTEXT * h * w : (CONTEXT + 1) * h * w]
        log_q = self.log_q(context).transpose(1, 2)  # (B, S, h * w)
        q = (1 - self.floor) * log_q.exp() + self.floor / S
        prior = (p.view(B, 1, -1) * q).flatten(1)
        probs = self.class_probs(maps.flatten(0, 1)).view(B, S * h * w, -1)
        P = (prior[..., None] * probs).sum(1)
        nll = F.nll_loss(torch.log(P.clamp_min(1e-7)), y)
        posterior = prior.detach() * probs.detach()[torch.arange(B, device=y.device), :, y]
        posterior = posterior / posterior.sum(1, keepdim=True).clamp_min(1e-12)
        em = -(posterior * log_q.flatten(1)).sum(1).mean()
        joint = prior.view(B, S, h, w)
        window = self.window_loss(probs.view(B, S, h, w, -1), y, signs, shifts, grid, steps)
        return nll + em + window + negative_entropy(joint), P

    def window_loss(self, probs, y, signs, shifts, grid, steps):
        """At the cells near the sign center, the window that fits the sign is trained toward its class, and windows
        that are at least a factor of two too small or too large toward the background."""
        log_scale = torch.log2(torch.tensor(SCALES, device=probs.device))
        terms = []
        for b, sign in enumerate(signs):
            if sign is None:
                continue
            center = torch.tensor(sign[:2], device=probs.device) + shifts[b].to(probs.device)
            near = ((grid - center).abs() <= 0.75 * steps).all(-1)
            if not near.any():
                continue
            octaves = (log_scale - math.log2(sign[2] / SIGN_SIZE)).abs()
            log_p = torch.log(probs[b][:, near].clamp_min(1e-7))  # (S, n, classes)
            k = int(octaves.argmin())
            if octaves[k] <= 0.75:
                terms.append(-log_p[k, :, y[b]])
            terms.append(-log_p[octaves >= 1, :, 0].flatten())
        return torch.cat(terms).mean() if terms else probs.new_zeros(())


MODELS = {"ats": AttentionSampling, "mixture": ScaleMixture}


def checkpoint_path(run, epoch):
    return os.path.join(run, f"weights_e{epoch:03d}.pt")
