"""Training losses of the window detectors.

targets holds, for each image, the signs (n, 5) = box and class, and the ignore regions (m, 4).
"""

import torch
import torch.nn.functional as F
from torchvision.ops import sigmoid_focal_loss

from .anchors import encode, make_anchors

MAX_POSITIVES = 64  # positive windows per image
N_RANDOM = 16  # random background windows per image


def focal(logits, target):
    return sigmoid_focal_loss(logits, target, alpha=0.25, gamma=2.0, reduction="none")


def box_loss(offsets, target):
    return F.smooth_l1_loss(offsets, target, beta=1 / 9, reduction="sum")


def proposal_loss(objectness, log_q, assigned):
    """Losses of the objectness and of the scale distribution.

    The target of the objectness is 1 at the cells with a positive window. At these cells, the target of q(k | i, j)
    is the IoU of the positive windows, normalized over the scales.
    """
    B, h, w, S = log_q.shape
    target, mask, q_terms = torch.zeros_like(objectness), torch.ones_like(objectness), []
    for b, (labels, _, max_iou) in enumerate(assigned):
        L = labels.view(S, h, w)
        positive = (L > 0).any(0)
        target[b] = positive.float()
        mask[b] = (~((L < 0).any(0) & ~positive)).float()
        if positive.any():
            iou = (max_iou.view(S, h, w) * (L > 0)).permute(1, 2, 0)[positive]
            q_terms.append(-(iou / iou.sum(1, keepdim=True) * log_q[b][positive]).sum(1))
    l_obj = (focal(objectness, target) * mask).sum() / target.sum().clamp_min(1.0)
    l_q = torch.cat(q_terms).mean() if q_terms else objectness.new_zeros(())
    return l_obj, l_q


def pick_windows(labels, drawn):
    """All positive windows, the drawn windows that are not ignored, and random background windows."""
    device = labels.device
    pos = (labels > 0).nonzero().flatten()
    if len(pos) > MAX_POSITIVES:
        pos = pos[torch.randperm(len(pos), device=device)[:MAX_POSITIVES]]
    drawn = drawn[labels[drawn] >= 0]
    bg = (labels == 0).nonzero().flatten()
    rnd = bg[torch.randint(0, len(bg), (N_RANDOM,), device=device)] if len(bg) else bg
    return torch.unique(torch.cat([pos, drawn, rnd]))


def mc_loss(model, x, targets, N=16):
    """Proposal losses, and cross-entropy and box loss on the positive, drawn and random windows."""
    x = model.linear_transform(x)
    H, W = x.shape[-2:]
    objectness, log_q, head_maps = model.proposals(x)
    h, w = objectness.shape[1:]
    anchors = make_anchors(H, W, x.device, model.sides)
    with torch.no_grad():
        k, i, j = model.draw(objectness, log_q, N, floor=model.scale_floor).unbind(-1)
        drawn = (k * h + i) * w + j
    assigned = [model.assign(anchors, gt, ignore) for gt, ignore in targets]
    windows, labels, offsets_target = [], [], []
    for b, ((gt, _), (label, match, _)) in enumerate(zip(targets, assigned)):
        sel = pick_windows(label, drawn[b])
        windows.append(torch.stack([torch.full_like(sel, b), sel // (h * w), sel % (h * w) // w, sel % w], 1))
        labels.append(label[sel])
        sel = sel[label[sel] > 0]
        offsets_target.append(encode(anchors[sel], gt[match[sel], :4]))
    labels, offsets_target = torch.cat(labels), torch.cat(offsets_target)
    logits, offsets = model.predict(model.window_features(x, head_maps, torch.cat(windows)))
    l_obj, l_q = proposal_loss(objectness, log_q, assigned)
    l_cls = F.cross_entropy(logits, labels)
    l_box = box_loss(offsets[labels > 0], offsets_target) / max(1, len(offsets_target))
    stats = {
        "obj": l_obj,
        "q": l_q,
        "cls": l_cls,
        "box": l_box,
        "cls_error": (logits.argmax(1) != labels).float().mean(),
        "positives": (labels > 0).sum() / len(x),
    }
    return l_obj + l_q + l_cls + l_box, stats


def dense_loss(model, x, targets):
    """Focal loss on every window that is not ignored and box loss on the positive ones; proposal losses if any."""
    x = model.linear_transform(x)
    H, W = x.shape[-2:]
    maps = model.level_maps(x, model.levels)
    anchors = make_anchors(H, W, x.device, model.sides)
    logits, offsets = model.predict(model.all_window_features(model.head_maps(maps), H, W).flatten(0, 1))
    assigned = [model.assign(anchors, gt, ignore) for gt, ignore in targets]
    labels = torch.cat([a[0] for a in assigned])
    offsets_target = []
    for (gt, _), (label, match, _) in zip(targets, assigned):
        sel = (label > 0).nonzero().flatten()
        offsets_target.append(encode(anchors[sel], gt[match[sel], :4]))
    positive, valid = labels > 0, labels >= 0
    n = positive.sum().clamp_min(1)
    one_hot = F.one_hot(labels.clamp_min(0), logits.shape[1])[:, 1:].float()
    l_cls = focal(logits[valid][:, 1:], one_hot[valid]).sum() / n
    l_box = box_loss(offsets[positive], torch.cat(offsets_target)) / n
    loss = l_cls + l_box
    with torch.no_grad():
        errors = logits[positive][:, 1:].argmax(1) + 1 != labels[positive]
    stats = {"cls": l_cls, "box": l_box, "cls_error": errors.sum() / n, "positives": positive.sum() / len(x)}
    if model.has_proposals:
        l_obj, l_q = proposal_loss(*model.proposal_maps(maps, H, W), assigned)
        loss = loss + l_obj + l_q
        stats.update(obj=l_obj, q=l_q)
    return loss, stats
