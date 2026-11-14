"""Normalized geometry and differentiable quadrilateral sampling."""

import torch
from torch import Tensor
from torch.nn import functional as F


def cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    center, size = boxes[..., :2], boxes[..., 2:]
    return torch.cat((center - size / 2, center + size / 2), -1)


def xyxy_to_cxcywh(boxes: Tensor) -> Tensor:
    return torch.cat(((boxes[..., :2] + boxes[..., 2:]) / 2, boxes[..., 2:] - boxes[..., :2]), -1)


def box_iou(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    intersection = (torch.minimum(a[..., :, None, 2:], b[..., None, :, 2:]) - torch.maximum(a[..., :, None, :2], b[..., None, :, :2])).clamp(min=0).prod(-1)
    area_a = (a[..., 2:] - a[..., :2]).clamp(min=0).prod(-1)
    area_b = (b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1)
    union = area_a[..., :, None] + area_b[..., None, :] - intersection
    return intersection / union.clamp(min=1e-8), union


def generalized_box_iou(a: Tensor, b: Tensor) -> Tensor:
    iou, union = box_iou(a, b)
    enclosing = (torch.maximum(a[..., :, None, 2:], b[..., None, :, 2:]) - torch.minimum(a[..., :, None, :2], b[..., None, :, :2])).clamp(min=0).prod(-1)
    return iou - (enclosing - union) / enclosing.clamp(min=1e-8)


def box_corners(boxes: Tensor) -> Tensor:
    xy = cxcywh_to_xyxy(boxes)
    x1, y1, x2, y2 = xy.unbind(-1)
    return torch.stack((torch.stack((x1, y1), -1), torch.stack((x2, y1), -1), torch.stack((x2, y2), -1), torch.stack((x1, y2), -1)), -2)


def inverse_sigmoid(x: Tensor) -> Tensor:
    return torch.logit(x.clamp(1e-5, 1 - 1e-5))


def sample_quads(features: Tensor, batch_ids: Tensor, quads: Tensor, size=(8, 32)) -> Tensor:
    """Bilinear quadrilateral warp; corners are TL, TR, BR, BL in reading order.

    This is a bilinear surface warp, not an exact projective homography.
    Coordinates and grid_sample use the same align_corners=False convention.
    """
    h, w = size
    v = (torch.arange(h, device=features.device, dtype=torch.float32) + 0.5) / h
    u = (torch.arange(w, device=features.device, dtype=torch.float32) + 0.5) / w
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    tl, tr, br, bl = quads.float().unbind(1)
    grid = ((1-uu)[None, ..., None] * (1-vv)[None, ..., None] * tl[:, None, None]
            + uu[None, ..., None] * (1-vv)[None, ..., None] * tr[:, None, None]
            + uu[None, ..., None] * vv[None, ..., None] * br[:, None, None]
            + (1-uu)[None, ..., None] * vv[None, ..., None] * bl[:, None, None])
    # Pack every image's regions into one sampling grid. Indexing the entire
    # feature map once per plate would multiply high-resolution activation memory.
    if not len(batch_ids):
        return features.new_empty((0,features.shape[1],h,w))
    counts = torch.bincount(batch_ids,minlength=len(features))
    maximum = int(counts.max())
    order = batch_ids.argsort(stable=True)
    sorted_ids = batch_ids[order]
    starts = counts.cumsum(0)-counts
    ranks = torch.arange(len(batch_ids),device=batch_ids.device)-starts[sorted_ids]
    packed = grid.new_zeros((len(features),maximum,h,w,2))
    packed[sorted_ids,ranks] = grid[order]
    packed = packed.reshape(len(features),maximum*h,w,2)
    sampled = F.grid_sample(features,(packed*2-1).to(features.dtype),align_corners=False)
    sampled = sampled.reshape(len(features),features.shape[1],maximum,h,w).permute(0,2,1,3,4)
    sorted_samples = sampled[sorted_ids,ranks]
    return sorted_samples[order.argsort()]
