"""The window detectors of the paper: Monte Carlo, dense and hybrid, with five window sizes or one.

The position and the scale of a window are latent variables with the proposal distribution
    pi(k, i, j) = p(i, j) q(k | i, j),
where p is a softmax over the objectness of the cells of an 8 px grid and q is a distribution over five window sizes.
Both are predicted from the three coarse pyramid levels, which are computed for the whole image. The features of the
two zoomed levels are computed only on patches around the selected windows. One small head reads every selected window,
whatever its size, and a classifier and a box regressor follow.

kind             windows   proposals   classifier         use in the paper
"mc"             5 scales  yes         softmax            MC-YOLOv8s, MC-DINOv3
"dense"          5 scales  no          sigmoid (focal)    dense 5-scale model: every window is scored
"hybrid"         5 scales  yes         sigmoid (focal)    window head trained densely, windows sampled at test time
"mc_1scale"      64 px     yes         softmax            ablation
"dense_1scale"   64 px     no          sigmoid (focal)    ablation
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms

from .anchors import COARSE, LEVELS, SIDES, assign, assign_centers, decode, grid_centers, make_anchors
from .layers import ImageLinearTransform, L2Normalize, WindowHead, extract_patches, keras_init, sample_map
from .trunks import build_trunk

KINDS = ("mc", "dense", "hybrid", "mc_1scale", "dense_1scale")
PAD = 32  # zero padding of every resized image (px)
PRIOR_LOGIT = -math.log(99.0)  # initial score of 0.01 for the objectness and for sigmoid classifiers


def position_network(channels, hidden):
    """Objectness logit of every cell."""
    return nn.Sequential(
        nn.Conv2d(channels, hidden, 1),
        nn.GELU(),
        nn.Conv2d(hidden, hidden, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(hidden, hidden, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(hidden, 1, 1),
    )


class WindowDetector(nn.Module):
    def __init__(
        self, n_classes, kind="mc", trunk="yolov8s", trunk_weights=None, patch=192, scale_floor=0.05, dim=128, hidden=64
    ):
        """n_classes includes the background class 0; patch is the side of the zoomed patches (px)."""
        super().__init__()
        assert kind in KINDS, kind
        self.kind = kind
        one_scale = kind.endswith("_1scale")
        self.levels = (2,) if one_scale else tuple(range(len(LEVELS)))  # pyramid level of each window size
        self.coarse = tuple(k for k in COARSE if k in self.levels)
        self.sides = tuple(SIDES[k] for k in self.levels)
        self.assign = assign_centers if one_scale else assign
        self.has_proposals = kind in ("mc", "hybrid", "mc_1scale")
        self.sigmoid = kind in ("dense", "hybrid", "dense_1scale")
        self.patch, self.scale_floor, self.dim = patch, scale_floor, dim

        self.linear_transform = ImageLinearTransform()
        self.feature, self.stride = build_trunk(trunk, trunk_weights)
        channels, self.win = self.feature.out_channels, 64 // self.stride
        self.head = WindowHead(channels, dim, self.stride)
        self.l2 = L2Normalize()
        self.classifier = keras_init(nn.Linear(dim, n_classes))
        self.regressor = nn.Linear(dim, 4)
        nn.init.zeros_(self.regressor.weight)
        nn.init.zeros_(self.regressor.bias)
        if self.sigmoid:
            nn.init.constant_(self.classifier.bias[1:], PRIOR_LOGIT)
        if self.has_proposals:
            fused = channels * len(self.coarse)
            self.pos_head = position_network(fused, hidden)
            nn.init.constant_(self.pos_head[-1].bias, PRIOR_LOGIT)
            if not one_scale:
                self.scale_mlp = nn.Sequential(
                    nn.LayerNorm(fused), nn.Linear(fused, hidden), nn.GELU(), nn.Linear(hidden, len(LEVELS))
                )

    # -------------------------------------------------------------------------------- feature maps
    def feat_coord(self, y, f):
        """Image coordinate -> continuous coordinate on the padded map of a level resized by f."""
        return (y * f + PAD) / self.stride

    def head_coord(self, y, f):
        """Image coordinate of a window center -> coordinate on the output of the window head."""
        return self.feat_coord(y, f) - self.win / 2 + 0.5

    def level_maps(self, x, levels):
        """Trunk features of the whole image: {level: (map (B, C, h, w), fy, fx)}."""
        H, W = x.shape[-2:]
        out = {}
        for k in levels:
            f = LEVELS[k]
            h, w = int(round(H * f)), int(round(W * f))
            xk = x
            if (h, w) != (H, W):
                xk = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False, antialias=f < 1)
            out[k] = (self.feature.pooled(F.pad(xk, (PAD,) * 4)), h / H, w / W)
        return out

    def head_maps(self, maps):
        """Window-head outputs of trunk feature maps, in the same format."""
        return {k: (self.head(m), fy, fx) for k, (m, fy, fx) in maps.items()}

    def _grid(self, B, H, W, device):
        ys, xs = grid_centers(H, W, device)
        return ys.view(1, -1, 1).expand(B, -1, len(xs)), xs.view(1, 1, -1).expand(B, len(ys), -1)

    def _read_head(self, m, fy, fx, ys, xs):
        """Features of the windows centered at image coordinates ys, xs (B, ...)."""
        return sample_map(m, self.head_coord(ys, fy), self.head_coord(xs, fx))

    def all_window_features(self, head_maps, H, W):
        """Features (B, S * h * w, D) of every window, in the order of make_anchors."""
        first = head_maps[self.levels[0]][0]
        ys, xs = self._grid(first.shape[0], H, W, first.device)
        f = torch.stack([self._read_head(*head_maps[k], ys, xs) for k in self.levels], 1)
        return f.reshape(len(f), -1, f.shape[-1])

    def zoomed_features(self, x, centers, k):
        """Window features at a zoomed level from local patches; centers (M, 3) = (image, y, x).

        The patches are aligned with the pixel grid of the complete zoomed level, so the result differs from the
        dense computation only by the context that is missing at the patch border.
        """
        H, W = x.shape[-2:]
        fy, fx = round(H * LEVELS[k]) / H, round(W * LEVELS[k]) / W
        side, st = self.patch, self.stride
        half = side // st // 2
        out = torch.zeros(len(centers), self.dim, device=x.device)
        for b in centers[:, 0].unique().tolist():
            sel = centers[:, 0] == b
            cy, cx = centers[sel][:, 1], centers[sel][:, 2]
            y0 = torch.floor(self.feat_coord(cy, fy)) - half  # patch corner, in feature px
            x0 = torch.floor(self.feat_coord(cx, fx)) - half
            sy, sx = (st * y0 - PAD) / fy, (st * x0 - PAD) / fx  # the same corner in image px
            center = torch.stack([sy + side / 2 / fy, sx + side / 2 / fx], -1)[None]
            size = torch.stack([torch.full_like(sy, side / fy), torch.full_like(sx, side / fx)], -1)[None]
            patches = extract_patches(x[int(b) : int(b) + 1], center, size, side).reshape(-1, 3, side, side)
            head_map = self.head(self.feature.pooled(patches))
            ey = (self.head_coord(cy, fy) - y0)[:, None]
            ex = (self.head_coord(cx, fx) - x0)[:, None]
            out[sel] = sample_map(head_map, ey, ex)[:, 0]
        return out

    def window_features(self, x, head_maps, windows):
        """Features (M, D) of windows (M, 4) = (image, k, i, j).

        Levels in head_maps are read from the dense maps, the others are computed on local patches.
        """
        ys, xs = grid_centers(*x.shape[-2:], x.device)
        cy, cx = ys[windows[:, 2]], xs[windows[:, 3]]
        feats = torch.zeros(len(windows), self.dim, device=x.device)
        for s, k in enumerate(self.levels):
            sel = (windows[:, 1] == s).nonzero().flatten()
            if not len(sel):
                continue
            if k in head_maps:
                m, fy, fx = head_maps[k]
                for b in windows[sel, 0].unique().tolist():
                    i = sel[windows[sel, 0] == b]
                    v = self._read_head(m[b : b + 1], fy, fx, cy[i][None], cx[i][None])[0]
                    feats = feats.index_put((i,), v)
            else:
                centers = torch.stack([windows[sel, 0].float(), cy[sel], cx[sel]], -1)
                feats = feats.index_put((sel,), self.zoomed_features(x, centers, k))
        return feats

    # ------------------------------------------------------------------- proposals and predictions
    def fused_grid(self, maps, H, W):
        """Features of the coarse levels at the cell centers, concatenated: (B, C', h, w)."""
        first = maps[self.coarse[0]][0]
        ys, xs = self._grid(first.shape[0], H, W, first.device)
        parts = []
        for k in self.coarse:
            m, fy, fx = maps[k]
            parts.append(sample_map(m, self.feat_coord(ys, fy), self.feat_coord(xs, fx)).permute(0, 3, 1, 2))
        return torch.cat(parts, 1)

    def proposal_maps(self, maps, H, W):
        """Objectness logits (B, h, w) and log q(k | i, j) (B, h, w, S) from the trunk features."""
        fused = self.fused_grid(maps, H, W)
        objectness = self.pos_head(fused)[:, 0]
        if len(self.levels) == 1:
            return objectness, objectness.new_zeros(*objectness.shape, 1)
        context = F.avg_pool2d(fused, 3, stride=1, padding=1, count_include_pad=False)
        return objectness, torch.log_softmax(self.scale_mlp(context.permute(0, 2, 3, 1)), -1)

    def proposals(self, x):
        """Proposal maps and the window-head maps of the coarse levels."""
        maps = self.level_maps(x, self.coarse)
        return *self.proposal_maps(maps, *x.shape[-2:]), self.head_maps(maps)

    def draw(self, objectness, log_q, N, floor=0.0, T=1.0):
        """N windows (k, i, j) per image with replacement: (i, j) ~ softmax(objectness / T), then k ~ q.

        floor mixes q with the uniform distribution (used in training).
        """
        B, h, w = objectness.shape
        cell = torch.multinomial(torch.softmax(objectness.reshape(B, -1) / T, -1), N, replacement=True)
        i, j = cell // w, cell % w
        q = log_q.exp()[torch.arange(B, device=cell.device)[:, None], i, j]
        q = (1 - floor) * q + floor / q.shape[-1]
        k = torch.multinomial(q.reshape(B * N, -1), 1).reshape(B, N)
        return torch.stack([k, i, j], -1)

    def predict(self, feats):
        """Class logits and box offsets of window features."""
        return self.classifier(self.l2(feats)), self.regressor(feats)

    def postprocess(self, windows, logits, offsets, score_min=0.01, nms_iou=0.5, max_det=100, pre_nms=2000):
        """Detections from the predictions of windows (M, 4): score threshold, box decoding, class-wise NMS."""
        prob = torch.sigmoid(logits) if self.sigmoid else torch.softmax(logits, -1)
        scores, classes = prob[:, 1:].max(1)
        keep = (scores >= score_min).nonzero().flatten()
        if self.sigmoid and len(keep) > pre_nms:
            keep = keep[scores[keep].topk(pre_nms).indices]
        boxes, scores, classes = decode(windows[keep], offsets[keep]), scores[keep], classes[keep] + 1
        keep = batched_nms(boxes[:, [1, 0, 3, 2]], scores, classes, nms_iou)[:max_det]
        return {"boxes": boxes[keep], "scores": scores[keep], "classes": classes[keep], "windows": windows}

    @torch.no_grad()
    def detect(self, x, N=None, T=1.0):
        """Detections for each image: boxes, scores, classes, and the windows that were evaluated.

        Draws N windows at sampling temperature T. With N = None, or without proposals, every window is evaluated.
        """
        x = self.linear_transform(x)
        B, _, H, W = x.shape
        anchors = make_anchors(H, W, x.device, self.sides)
        if N is None or not self.has_proposals:
            feats = self.all_window_features(self.head_maps(self.level_maps(x, self.levels)), H, W)
            return [self.postprocess(anchors, *self.predict(f)) for f in feats]
        objectness, log_q, head_maps = self.proposals(x)
        h, w = objectness.shape[1:]
        out = []
        for b in range(B):
            kij = torch.unique(self.draw(objectness[b : b + 1], log_q[b : b + 1], N, T=T)[0], dim=0)
            feats = self.window_features(x, head_maps, F.pad(kij, (1, 0), value=b))
            flat = (kij[:, 0] * h + kij[:, 1]) * w + kij[:, 2]
            out.append(self.postprocess(anchors[flat], *self.predict(feats)))
        return out
