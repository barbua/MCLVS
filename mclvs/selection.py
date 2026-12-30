"""Rules that select the windows of a 5-scale detector at test time.

All rules share one proposal pass per image, so they see the same distribution and, where they sample, the same cells.

rule              windows
mc@N              N draws with replacement, (i, j) ~ p, then k ~ q(k | i, j); duplicates are merged
top@M             the M most probable windows; zoomed levels are computed for the whole image
top_sparse@M      the same windows; zoomed levels are computed on patches, as for mc
wor@M             M windows drawn without replacement from the same joint distribution
all               every window
<scale>@N         the cells of mc@N with another choice of the scale: argmax (of q), prior (one distribution for all
                  cells), oracle (the scale with the best IoU with a sign), all5 (all five), fixed0 ... fixed4
For top, top_sparse and wor, M can be written mN: the number of distinct windows of mc@N on the same image.
"""

import torch

from .anchors import ZOOMED, box_iou, make_anchors
from .metrics import cpu

SCALE_RULES = ("argmax", "prior", "oracle", "all5", "fixed0", "fixed1", "fixed2", "fixed3", "fixed4")
CHUNK = 8192  # windows per forward pass


class Proposals:
    """The proposal distribution of one image, x (1, 3, H, W), at sampling temperature T."""

    def __init__(self, model, x, T, maps=None):
        self.model, self.x = model, model.linear_transform(x)
        H, W = x.shape[-2:]
        objectness, log_q, self.head_maps = maps or model.proposals(self.x)
        self.objectness, self.log_q = objectness[0], log_q[0]  # (h, w), (h, w, S)
        self.h, self.w = self.objectness.shape
        self.n_scales = self.log_q.shape[-1]
        self.anchors = make_anchors(H, W, x.device)
        self.p = torch.softmax(self.objectness.reshape(-1) / T, 0)  # over the cells
        log_p = torch.log(self.p.clamp_min(1e-30)).view(self.h, self.w, 1)
        self.log_joint = (log_p + self.log_q).permute(2, 0, 1).reshape(-1)  # over the windows (k, i, j)
        self._dense = None

    def dense_head_maps(self):
        """Window-head maps of all five levels."""
        if self._dense is None:
            self._dense = self.head_maps | self.model.head_maps(self.model.level_maps(self.x, ZOOMED))
        return self._dense

    def windows(self, index):
        """Window index -> (k, i, j)."""
        cell = index % (self.h * self.w)
        return torch.stack([index // (self.h * self.w), cell // self.w, cell % self.w], 1)

    def at_cells(self, k, cells):
        """Distinct windows of scale k (N,) at cells (N,)."""
        return torch.unique(torch.stack([k, cells // self.w, cells % self.w], 1), dim=0)

    # --------------------------------------------------------------------------------------- rules
    def draw_cells(self, N, generator):
        return torch.multinomial(self.p, N, replacement=True, generator=generator)

    def q(self, cells):
        return self.log_q.exp()[cells // self.w, cells % self.w]

    def sample(self, N, generator):
        cells = self.draw_cells(N, generator)
        return self.at_cells(torch.multinomial(self.q(cells), 1, generator=generator)[:, 0], cells)

    def rescale(self, cells, rule, generator, prior=None, signs=None):
        """Windows at given cells with an alternative choice of the scale."""
        if rule == "all5":
            k = torch.arange(self.n_scales, device=cells.device).repeat_interleave(len(cells))
            return self.at_cells(k, cells.repeat(self.n_scales))
        if rule == "argmax":
            k = self.q(cells).argmax(1)
        elif rule == "prior":
            k = torch.multinomial(prior.expand(len(cells), -1), 1, generator=generator)[:, 0]
        elif rule == "oracle":  # q at the cells where no window touches a sign
            k = torch.multinomial(self.q(cells), 1, generator=generator)[:, 0]
            if signs is not None and len(signs):
                boxes = self.anchors.view(self.n_scales, -1, 4)[:, cells].reshape(-1, 4)
                iou, best = box_iou(boxes, signs[:, :4]).max(1).values.view(self.n_scales, -1).max(0)
                k = torch.where(iou > 0, best, k)
        else:
            k = torch.full_like(cells, int(rule.removeprefix("fixed")))
        return self.at_cells(k, cells)

    def select(self, config, generator, prior=None, signs=None, n_windows=None):
        """Windows (k, i, j) of a rule and whether the zoomed levels are computed for the whole image.

        n_windows: number of windows of the matched rules (`mN`).
        """
        rule, _, arg = config.partition("@")
        if rule == "all":
            return self.windows(torch.arange(len(self.log_joint), device=self.p.device)), True
        if rule == "mc":
            return self.sample(int(arg), generator), False
        if rule in SCALE_RULES:
            return self.rescale(self.draw_cells(int(arg), generator), rule, generator, prior, signs), False
        n = min(n_windows if arg.startswith("m") else int(arg), len(self.log_joint))
        if rule in ("top", "top_sparse"):
            return self.windows(self.log_joint.topk(n).indices), rule == "top"
        if rule == "wor":  # Gumbel top-n
            u = torch.rand(len(self.log_joint), generator=generator, device=self.p.device).clamp(1e-20, 1 - 1e-7)
            return self.windows((self.log_joint - torch.log(-torch.log(u))).topk(n).indices), False
        raise ValueError(config)

    # --------------------------------------------------------------------------------- predictions
    def features(self, windows, dense=False):
        head_maps = self.dense_head_maps() if dense else self.head_maps
        image = windows.new_zeros(len(windows), 1)
        parts = torch.cat([image, windows], 1).split(CHUNK)
        return torch.cat([self.model.window_features(self.x, head_maps, p) for p in parts])

    def boxes(self, windows):
        return self.anchors[(windows[:, 0] * self.h + windows[:, 1]) * self.w + windows[:, 2]]

    def detect(self, windows, dense=False):
        """Detections, with the number of evaluated windows and of windows at the zoomed levels."""
        d = self.model.postprocess(self.boxes(windows), *self.model.predict(self.features(windows, dense)))
        zoomed = int((windows[:, 0] <= max(ZOOMED)).sum())
        return cpu(d) | {"n_windows": len(windows), "n_zoomed": zoomed}


def make_generator(seed, device="cuda"):
    return torch.Generator(device=device).manual_seed(seed)


def draw_seed(draw, image, base=1000):
    return base + 100003 * draw + image


@torch.no_grad()
def select_and_detect(model, x, T, config, seed):
    """Detections of one image with one rule."""
    p = Proposals(model, x, T)
    return p.detect(*p.select(config, make_generator(seed, x.device)))
