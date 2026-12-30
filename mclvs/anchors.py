"""Windows (anchors) of the five-scale detector, box arithmetic and training targets.

Boxes are (y0, x0, y1, x1) in pixels of the input image. A window is a triple (k, i, j): a scale index k and a cell
(i, j) of an 8 px grid. Scale k reads a window of WINDOW * SCALES[k] px, which is WINDOW px after the image is resized
by LEVELS[k].
"""

import torch

SCALES = (0.5, 2**-0.5, 1.0, 2**0.5, 2.0)
LEVELS = tuple(1.0 / s for s in SCALES)  # image resize factors: 2, 1.41, 1, 0.71, 0.5
COARSE = (2, 3, 4)  # levels whose feature maps are computed for the whole image
ZOOMED = (0, 1)  # levels computed on patches around the selected windows
WINDOW = 64  # window side after resizing (px)
SIDES = tuple(WINDOW * s for s in SCALES)  # window sides in the image: 32, 45, 64, 90, 128 px
GRID = 8  # cell stride (px)


def grid_centers(H, W, device):
    """Row and column coordinates of the cell centers."""
    ys = torch.arange(H // GRID, device=device, dtype=torch.float32) * GRID + GRID / 2
    xs = torch.arange(W // GRID, device=device, dtype=torch.float32) * GRID + GRID / 2
    return ys, xs


def make_anchors(H, W, device, sides=SIDES):
    """All windows as boxes (S * h * w, 4), in the order (k, i, j)."""
    ys, xs = grid_centers(H, W, device)
    S = len(sides)
    cy = ys.view(1, -1, 1).expand(S, -1, len(xs))
    cx = xs.view(1, 1, -1).expand(S, len(ys), -1)
    half = torch.tensor(sides, device=device).view(S, 1, 1) / 2
    return torch.stack([cy - half, cx - half, cy + half, cx + half], -1).reshape(-1, 4)


# ------------------------------------------------------------------------------------------------ boxes
def box_area(b):
    return (b[..., 2] - b[..., 0]).clamp_min(0) * (b[..., 3] - b[..., 1]).clamp_min(0)


def box_inter(a, b):
    """Intersection areas (K, n) of boxes a (K, 4) and b (n, 4)."""
    y0 = torch.maximum(a[:, None, 0], b[None, :, 0])
    x0 = torch.maximum(a[:, None, 1], b[None, :, 1])
    y1 = torch.minimum(a[:, None, 2], b[None, :, 2])
    x1 = torch.minimum(a[:, None, 3], b[None, :, 3])
    return (y1 - y0).clamp_min(0) * (x1 - x0).clamp_min(0)


def box_iou(a, b):
    inter = box_inter(a, b)
    return inter / (box_area(a)[:, None] + box_area(b)[None, :] - inter).clamp_min(1e-9)


def box_side(b):
    """Size of a box: the square root of its area."""
    return torch.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))


def _center_size(b):
    h, w = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    return (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, h, w


def encode(anchors, boxes):
    """Regression targets of windows (M, 4) for their matched boxes (M, 4)."""
    acy, acx, ah, aw = _center_size(anchors)
    cy, cx, h, w = _center_size(boxes)
    return torch.stack([(cy - acy) / ah, (cx - acx) / aw, torch.log(h / ah), torch.log(w / aw)], -1)


def decode(anchors, offsets):
    """Boxes from windows (M, 4) and predicted offsets (M, 4)."""
    acy, acx, ah, aw = _center_size(anchors)
    cy, cx = acy + offsets[:, 0] * ah, acx + offsets[:, 1] * aw
    h, w = ah * torch.exp(offsets[:, 2].clamp(-2, 2)), aw * torch.exp(offsets[:, 3].clamp(-2, 2))
    return torch.stack([cy - h / 2, cx - w / 2, cy + h / 2, cx + w / 2], -1)


# --------------------------------------------------------------------------------------- training targets
def _label(iou, gt, ignored, pos_iou, neg_iou, best_min):
    """Labels from the overlap (K, n) of every window with every sign; ignored (K,) marks windows on ignore regions."""
    K, device = len(ignored), ignored.device
    labels = torch.zeros(K, dtype=torch.long, device=device)
    match = torch.full((K,), -1, dtype=torch.long, device=device)
    max_iou = torch.zeros(K, device=device)
    if len(gt):
        max_iou, match = iou.max(1)
        labels[(max_iou >= neg_iou) & (max_iou < pos_iou)] = -1
        positive = max_iou >= pos_iou
        order = torch.arange(len(gt), device=device)
        best = iou.argmax(0)
        ok = iou[best, order] >= best_min
        positive[best[ok]] = True
        match[best[ok]] = order[ok]
        labels[positive] = gt[match[positive], 4].long()
    labels[ignored & (labels == 0)] = -1
    return labels, match, max_iou


def assign(anchors, gt, ignore, pos_iou=0.5, neg_iou=0.3):
    """Label every window from its IoU with the signs.

    anchors (K, 4); gt (n, 5) = box and class; ignore (m, 4). A window is positive if its IoU with a sign is at least
    pos_iou, or if it is the best window of that sign and its IoU is at least neg_iou. It is ignored if its IoU is
    between neg_iou and pos_iou, or if it contains at least half of an ignore region.
    Returns labels (K,) in {-1 ignored, 0 background, 1.. class}, the matched sign (K,) and the maximum IoU (K,).
    """
    ignored = torch.zeros(len(anchors), dtype=torch.bool, device=anchors.device)
    if len(ignore):
        covered = box_inter(anchors, ignore) / box_area(ignore)[None, :].clamp_min(1e-9)
        ignored = covered.max(1).values >= 0.5
    return _label(box_iou(anchors, gt[:, :4]), gt, ignored, pos_iou, neg_iou, best_min=neg_iou)


def translated_iou(anchors, boxes):
    """IoU (K, n) between each box and the same box moved to the center of each window; it ignores the size."""
    cy, cx = (anchors[:, 0] + anchors[:, 2]) / 2, (anchors[:, 1] + anchors[:, 3]) / 2
    by, bx, h, w = _center_size(boxes)
    inter = (h - (cy[:, None] - by).abs()).clamp_min(0) * (w - (cx[:, None] - bx).abs()).clamp_min(0)
    return inter / (2 * h * w - inter)


def assign_centers(anchors, gt, ignore, pos_iou=0.5, neg_iou=0.3):
    """Labels for the 1-scale models, whose 64 px window cannot reach IoU 0.3 with a small sign.

    Same rules as `assign` with the translated IoU; the best window of a sign is always positive.
    """
    ignored = torch.zeros(len(anchors), dtype=torch.bool, device=anchors.device)
    if len(ignore):
        ignored = translated_iou(anchors, ignore).max(1).values >= neg_iou
    return _label(translated_iou(anchors, gt[:, :4]), gt, ignored, pos_iou, neg_iou, best_min=0.0)
